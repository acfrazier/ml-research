manifest {
    apiVersion = 2,
    name = "Camp Multi-Skiller",
    version = "1.0",
    author = "CampCraft",
    description = "Process raw fish, logs, bones, and food in a single backpack sweep.",
    category = "Skilling",
    tags = { "cooking", "firemaking", "prayer", "inventory" },
    settings = {
        cookFirst = { type = "boolean", default = true, label = "Cook Raw salmon first" },
    },
    capabilities = {},
}

local step = 0

local function findBoneRow(api: Api)
    for _, row in ipairs(api.inventory.items()) do
        if row.name == "Bones" then
            return row
        end
    end
    return nil
end

return {
    tick = function(api: Api)
        if not api.status.inGame() or api.status.animating() then
            api.wait()
            return
        end
        step += 1
        local free = api.inventory.free()
        if step == 1 and api.settings.bool("cookFirst", true) and api.inventory.count(331) > 0 then
            api.inventory.useOnLoc(331, "Range")
            api.log("Step 1: cooking salmon by ID, free:", free)
            api.wait()
        elseif step == 2 and api.inventory.count("Tinderbox") > 0 and api.inventory.count("Logs") > 0 then
            api.inventory.useOn("Tinderbox", "Logs")
            api.log("Step 2: lighting logs, FM lvl:", (api.stat("firemaking") or { level = 1 }).level)
            api.wait()
        elseif step == 3 then
            local bone = findBoneRow(api)
            if bone ~= nil then
                api.interact.held(bone.name, "Bury", bone.slot, bone.id)
            end
            if api.inventory.count("Lobster") > 0 then
                api.inventory.option("Lobster", 1)
            end
            api.wait()
        else
            api.stop("Backpack sweep complete")
        end
    end,
}
