--!nonstrict
manifest {
    apiVersion = 2,
    name = "NPC Dialogue Driver",
    version = "1.0.0",
    author = "274bot",
    description = "Approaches a named NPC, initiates Talk-to, continues chat, and picks a reply option.",
    category = "Interaction",
    tags = { "npc", "dialog", "interaction" },
    settings = {
        npcName = {
            type = "string",
            default = "Shop keeper",
            label = "NPC name",
        },
        replyOption = {
            type = "number",
            default = 1,
            min = 1,
            max = 5,
            label = "Dialogue option",
        },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        local npcName = api.settings.str("npcName", "Shop keeper")
        local option = math.max(1, math.floor(api.settings.num("replyOption", 1)))

        local matches = api.npcs({ name = npcName, radius = 16 })
        if #matches == 0 then
            api.stop("npc not found: " .. npcName)
        end

        local target = matches[1]
        local approach = api.walk.near(target.tile.x, target.tile.z, target.tile.level, 2)
        if approach.failed then
            api.stop("unable to approach " .. target.name)
        end

        api.interact.npc(target.name, "Talk-to", target.index)
        api.wait()
        api.dialog.continue()
        api.wait()
        api.dialog.answer(option)
        api.wait()

        api.log("finished talking to", target.name, "option=" .. tostring(option))
        api.stop("dialogue complete")
    end,
}
