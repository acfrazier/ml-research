manifest {
    apiVersion = 2,
    name = "Bone Burier and Sustenance",
    version = "1.0",
    author = "AltarOps",
    description = "Bury carried bones by exact slot or item option and eat food if low HP.",
    category = "Skilling",
    tags = { "prayer", "bones", "sustenance" },
    settings = {
        buryMode = {
            type = "string",
            default = "exact-slot",
            options = { "exact-slot", "item-option" },
            optionLabels = { ["exact-slot"] = "Exact slot (held)", ["item-option"] = "Inventory option 1" },
            label = "Bury dispatch mode",
        },
        eatAtHp = { type = "number", default = 60, min = 10, max = 99, label = "Eat Lobster below HP" },
        maxActions = { type = "number", default = 3, min = 1, max = 28, label = "Actions before stop" },
    },
    capabilities = {},
}

local actions = 0

local function findSlot(api: Api, itemName: string)
    for _, row in ipairs(api.inventory.items()) do
        if row.name == itemName then
            return row
        end
    end
    return nil
end

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        if actions >= api.settings.num("maxActions", 3) then
            api.stop("Prayer pass complete")
        end
        local hp = api.stat("hitpoints")
        if hp ~= nil and hp.level < api.settings.num("eatAtHp", 60) and api.inventory.count("Lobster") > 0 then
            api.interact.heldByName("Lobster", "Eat")
            actions += 1
            api.wait()
            return
        end
        local bone = findSlot(api, "Bones")
        if bone == nil then
            api.stop("No Bones remaining in backpack")
        end
        if api.settings.str("buryMode", "exact-slot") == "exact-slot" then
            api.interact.held(bone.name, "Bury", bone.slot, bone.id)
        else
            api.inventory.option("Bones", 1)
        end
        actions += 1
        local pray = api.stat("prayer")
        api.log("Buried Bones, action:", actions, "Prayer lvl:", if pray ~= nil then pray.level else 1)
        api.wait()
    end,
}
